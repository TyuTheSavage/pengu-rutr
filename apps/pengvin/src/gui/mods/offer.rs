//! The rows of the mods PengVIn builds itself (`mod_builds::SPECS`) while the mods folder lacks
//! them: switching one on builds it into that folder, where it is a mod like any other.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use pengvin_gui::ModEntry;
use pengvin_gui::locale::en;

use super::icon::{self, Icon};
use super::s;
use crate::mod_builds::{self, Source, Spec};

/// Names an offer's row: no file the loader lists starts with `/`.
fn key(spec: &Spec) -> String {
    format!("/{}", spec.id)
}

/// The mod the row `row` offers, when it is an offer.
pub(super) fn find(row: &str) -> Option<&'static Spec> {
    row.strip_prefix('/').and_then(mod_builds::spec)
}

/// Its build is all that is left: nothing is wrong.
const SWITCH_ON_TO_BUILD: &str = en("Switching it on takes a few minutes the first time.");

/// One mod the mods folder lacks.
pub(super) struct Offer {
    spec: &'static Spec,
    /// Why switching it on can't build it here; `None` when it can.
    refused: Option<String>,
}

/// Why each mod PengVIn builds can't be built into one mods folder. Asking runs programs (git, a
/// compiler, pkg-config), so the page asks once and keeps the answers until Refresh.
#[derive(Clone)]
pub(super) struct Refusals {
    root: PathBuf,
    /// The checkout this program builds mods from, when it has one.
    checkout: Option<PathBuf>,
    why: HashMap<&'static str, Option<String>>,
}

impl Refusals {
    /// The answers for the mods folder `root`. `source` is where this program builds mods from, or
    /// why it can't; `None` when it can build every one into any folder.
    pub(super) fn of(root: &Path, source: &Result<Option<Source>, String>) -> Self {
        let why = mod_builds::SPECS
            .iter()
            .map(|spec| {
                let why = match source {
                    Err(why) => Some(why.clone()),
                    Ok(Some(source)) => source.refuses(spec, root),
                    Ok(None) => None,
                };
                (spec.id, why)
            })
            .collect();
        let checkout = source.as_ref().ok().and_then(Option::as_ref).map(|source| source.root.clone());
        Self { root: root.to_owned(), checkout, why }
    }

    /// Whether these are the answers for the mods folder `root`.
    pub(super) fn of_folder(&self, root: &Path) -> bool {
        self.root == root
    }

    /// The checkout this program builds mods from, when it has one.
    pub(super) fn checkout(&self) -> Option<&Path> {
        self.checkout.as_deref()
    }

    /// Whether `spec` can be built into the folder.
    pub(super) fn builds(&self, spec: &Spec) -> bool {
        matches!(self.why.get(spec.id), Some(None))
    }
}

/// The mods the mods folder `root` lacks, each with why it can't be built there, if it can't.
pub(super) fn read(root: &Path, refusals: &Refusals) -> Vec<Offer> {
    mod_builds::SPECS
        .iter()
        .filter(|spec| !spec.present(root))
        .map(|spec| Offer { spec, refused: refusals.why.get(spec.id).cloned().flatten() })
        .collect()
}

impl Offer {
    pub(super) fn row(self) -> ModEntry {
        let buildable = self.refused.is_none();
        ModEntry {
            file: s(key(self.spec)),
            id: s(self.spec.id),
            title: s(self.spec.name),
            label: s(en("Built in")),

            byline: s(self.spec.author),
            caption: s(self.spec.author),
            description: s(self.spec.description),
            note: s(if buildable { SWITCH_ON_TO_BUILD } else { "" }),
            problem: s(self.refused.unwrap_or_default()),
            icon: Icon::built_in(self.spec.icon).image(),
            initial: s(icon::initial(self.spec.name)),
            tint: icon::tint(self.spec.name),
            enabled: false,
            switchable: buildable,
            offered: true,
            ..ModEntry::default()
        }
    }
}
