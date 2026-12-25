//! What the phone keeps from one run to the next: the order of its apps, so that one whose mod is
//! off gets its place back when it returns, the player's folders, and the phone's background.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::layout;
use super::penguins::Look;
use super::state::MAX_FOLDERS;

/// The most apps remembered; past them, the ones that are not there go, the oldest first.
const MOST: usize = 256;
/// What a folder is called when the player gave it no name.
pub(super) const USUAL_NAME: &str = "New Folder";

/// What is behind a folder's apps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum Background {
    Plain,
    /// What the phone's home screen has.
    #[default]
    Phone,
    /// The title's picture of this name.
    Title(String),
    /// The player's picture in the file of this name.
    File(String),
}

impl Background {
    fn text(&self) -> String {
        match self {
            Background::Plain => "plain".into(),
            Background::Phone => "phone".into(),
            Background::Title(name) => format!("title:{name}"),
            Background::File(name) => format!("file:{name}"),
        }
    }

    fn of(text: &str) -> Self {
        match text.split_once(':') {
            Some(("title", name)) => Background::Title(name.into()),
            Some(("file", name)) => Background::File(name.into()),
            _ if text == "plain" => Background::Plain,
            _ => Background::Phone,
        }
    }
}

/// The part of a picture that shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct View {
    /// Percent of the size at which the picture just fills the place; below 100 there is room round
    /// it.
    pub zoom: u16,
    /// Where the part is, or the picture in the room, in percent of the way from the left and from
    /// the top.
    pub x: u8,
    pub y: u8,
}

impl Default for View {
    fn default() -> Self {
        Self {
            zoom: 100,
            x: 50,
            y: 50,
        }
    }
}

impl View {
    pub(super) const LEAST: u16 = 20;
    const MOST: u16 = 400;

    pub(super) fn moved(self, x: i32, y: i32, zoom: i32) -> Self {
        let place = |now: u8, by: i32| (i32::from(now) + by).clamp(0, 100) as u8;
        let zoom = i32::from(self.zoom) + zoom;
        Self {
            zoom: zoom.clamp(Self::LEAST.into(), Self::MOST.into()) as u16,
            x: place(self.x, x),
            y: place(self.y, y),
        }
    }
}

/// How the player set up a folder.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Setup {
    /// Its name, when it is not the usual one.
    pub name: Option<String>,
    pub icon: Look,
    pub background: Background,
    pub view: View,
}

impl Setup {
    pub(super) fn name(&self) -> &str {
        self.name.as_deref().unwrap_or(USUAL_NAME)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Folder {
    /// Its own number, below [`MAX_FOLDERS`], while it is there.
    pub number: u32,
    pub setup: Setup,
    /// The keys of the apps the player put in it.
    pub apps: Vec<String>,
}

impl Folder {
    fn new(number: u32) -> Self {
        let icon = Look::numbered(number);
        Self {
            number,
            setup: Setup {
                icon,
                ..Setup::default()
            },
            apps: Vec::new(),
        }
    }

    pub(super) fn name(&self) -> &str {
        self.setup.name()
    }
}

/// Where the player can put an app.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    Home,
    Folder(u32),
    NewFolder,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Places {
    /// The apps' keys, in the order they first came.
    keys: Vec<String>,
    /// Those there in this run.
    here: Vec<String>,
    /// The player's folders as they were made, none of them empty.
    pub folders: Vec<Folder>,
    /// The player's picture behind the phone's home screen, by its file.
    pub phone: Option<(String, View)>,
}

/// The file.
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Kept {
    apps: Vec<String>,
    folders: Vec<KeptFolder>,
    #[serde(skip_serializing_if = "Option::is_none")]
    phone: Option<KeptPhone>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
struct KeptFolder {
    number: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    icon_color: String,
    icon_penguin: String,
    background: String,
    view: View,
    apps: Vec<String>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct KeptPhone {
    file: String,
    view: View,
}

impl Places {
    /// Gives the app of `key` its place; true when it is a new one.
    pub(super) fn take(&mut self, key: &str) -> bool {
        if !self.here.iter().any(|k| k == key) {
            self.here.push(key.to_owned());
        }
        if self.keys.iter().any(|k| k == key) {
            return false;
        }
        self.keys.push(key.to_owned());
        if self.keys.len() > MOST
            && let Some(gone) = self.keys.iter().position(|k| !self.here.contains(k))
        {
            self.keys.remove(gone);
        }
        true
    }

    /// Where `key` comes among the apps.
    pub(super) fn rank(&self, key: &str) -> usize {
        let at = self.keys.iter().position(|k| k == key);
        at.unwrap_or(usize::MAX)
    }

    /// Whether the player changed the phone in a way that shows without PengVIn's apps.
    pub(super) fn changed(&self) -> bool {
        self.phone.is_some() || !self.folders.is_empty()
    }

    pub(super) fn folder(&self, number: u32) -> Option<&Folder> {
        self.folders.iter().find(|f| f.number == number)
    }

    pub(super) fn folder_mut(&mut self, number: u32) -> Option<&mut Folder> {
        self.folders.iter_mut().find(|f| f.number == number)
    }

    /// The number for one more folder: a free one, else that of the first with nothing to show, whose
    /// mods may never be back.
    fn next_folder(&self) -> Option<u32> {
        let shows = |key: &String| self.here.contains(key) || layout::is_title_key(key);
        let free = (0..MAX_FOLDERS).find(|&n| self.folder(n).is_none());
        let idle = || self.folders.iter().find(|f| !f.apps.iter().any(shows));
        free.or_else(|| idle().map(|f| f.number))
    }

    /// The icon one more folder has at first.
    pub(super) fn new_look(&self) -> Look {
        self.next_folder()
            .map_or_else(Look::default, Look::numbered)
    }

    /// These places with the app of `key` moved to `to`; none when there can be no more folders. A
    /// folder that is left empty goes.
    pub(super) fn moved(&self, key: &str, to: Place) -> Option<Self> {
        let mut new = self.clone();
        for folder in &mut new.folders {
            folder.apps.retain(|k| k != key);
        }
        let number = match to {
            Place::Home => None,
            Place::Folder(number) => Some(number),
            Place::NewFolder => {
                let number = new.next_folder()?;
                new.folders.retain(|f| f.number != number);
                new.folders.push(Folder::new(number));
                Some(number)
            }
        };
        if let Some(number) = number {
            new.folder_mut(number)?.apps.push(key.to_owned());
        }
        new.folders.retain(|f| !f.apps.is_empty());
        Some(new)
    }

    /// These places without folder `number`, its apps out of it.
    pub(super) fn without(&self, number: u32) -> Self {
        let mut new = self.clone();
        new.folders.retain(|f| f.number != number);
        new
    }

    /// Puts what an earlier run kept, as [`Places::text`] wrote it, before the new apps; true when
    /// there are new ones.
    pub(super) fn remember(&mut self, text: &str) -> Result<bool, toml::de::Error> {
        let kept: Kept = toml::from_str(text)?;
        let mut keys: Vec<String> = Vec::new();
        for key in kept.apps {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        self.keys = keys;
        self.folders.clear();
        for folder in kept.folders {
            let number = folder.number;
            if number >= MAX_FOLDERS || folder.apps.is_empty() {
                continue;
            }
            if self.folder(number).is_none() {
                self.folders.push(Folder::new(number));
            }
            if let Some(now) = self.folder_mut(number) {
                now.setup = Setup {
                    name: folder.name,
                    icon: Look::named(&folder.icon_color, &folder.icon_penguin),
                    background: Background::of(&folder.background),
                    view: folder.view.moved(0, 0, 0),
                };
                now.apps = folder.apps;
            }
        }
        let phone = kept.phone.filter(|p| !p.file.is_empty());
        self.phone = phone.map(|p| (p.file, p.view.moved(0, 0, 0)));
        let here = std::mem::take(&mut self.here);
        Ok(here.iter().fold(false, |new, key| self.take(key) | new))
    }

    pub(super) fn text(&self) -> Result<String, toml::ser::Error> {
        let folders = self.folders.iter().map(|folder| {
            let (color, penguin) = folder.setup.icon.names();
            KeptFolder {
                number: folder.number,
                name: folder.setup.name.clone(),
                icon_color: color.into(),
                icon_penguin: penguin.into(),
                background: folder.setup.background.text(),
                view: folder.setup.view,
                apps: folder.apps.clone(),
            }
        });
        let phone = self.phone.as_ref().map(|(file, view)| KeptPhone {
            file: file.clone(),
            view: *view,
        });
        toml::to_string(&Kept {
            apps: self.keys.clone(),
            folders: folders.collect(),
            phone,
        })
    }
}

/// Where a mods folder keeps them.
pub(super) fn path(mods: &Path) -> PathBuf {
    mods.join(".pengvin").join("phone.toml")
}
