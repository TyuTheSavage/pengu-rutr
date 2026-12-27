use std::rc::Rc;

use pengvin_gui::locale::en;
use pengvin_gui::{Page, PreviewStage};

use super::reports::Trouble as Report;
use super::view::s;
use super::{Activity, App, Snapshot, post, said};
use crate::diagnostics;
use crate::install::Channel;
use crate::run::clock;
use crate::run::nouveau::{self, Asked};
use crate::run::preview::{self, Stage, Trouble};
use crate::setup::Step;
use crate::setup::nouveau::Module;

fn building() {
    post(|app| app.app().set_message(s(en("Building the driver. You are logged out when it’s ready."))));
}

fn shown(stage: Option<Stage>) -> PreviewStage {
    match stage {
        None => PreviewStage::None,
        Some(Stage::Nightly) => PreviewStage::Nightly,
        Some(Stage::Card) => PreviewStage::Card,
        Some(Stage::Kernel) => PreviewStage::Kernel,
        Some(Stage::Setup) => PreviewStage::Setup,
        Some(Stage::Update) => PreviewStage::Update,
        Some(Stage::Switch) => PreviewStage::Driver,
        Some(Stage::Keep) => PreviewStage::Keep,
        Some(Stage::Ready) => PreviewStage::Ready,
    }
}

impl App {
    fn preview_stage(&self) -> Option<Stage> {
        self.state.borrow().snapshot.as_ref()?.loaded.as_ref().ok()?.preview
    }

    pub(super) fn show_preview(&self, snapshot: &Snapshot) {
        let app = self.app();
        let stage = snapshot.loaded.as_ref().ok().and_then(|loaded| loaded.preview);
        app.set_preview(shown(stage));
        app.set_preview_driver(snapshot.loaded.as_ref().is_ok_and(|loaded| loaded.preview_driver()));
        let trouble = stage.and_then(|_| preview::trouble()).map(|trouble| match trouble {
            Trouble::Card => en("The graphics card stopped in your last session."),
            Trouble::Computer => en("Your PC stopped during your last session."),
        });
        app.set_preview_trouble(s(trouble.unwrap_or_default()));
        let slower = snapshot.loaded.as_ref().ok().and_then(|loaded| loaded.slower_without.as_deref());
        app.set_driver_switch_slower(s(slower.unwrap_or_default()));
        app.set_preview_undone(s((stage == Some(Stage::Switch)).then(nouveau::undone).flatten().unwrap_or_default()));
    }

    /// Once what the player asked to set up is built, the next step comes up by itself.
    pub(super) fn go_on_with_preview(&self) {
        let stage = self.preview_stage();
        if std::mem::take(&mut self.state.borrow_mut().previewing) && stage == Some(Stage::Switch) {
            let app = self.app();
            app.set_setup_open(false);
            app.set_driver_switch_back(false);
            app.set_driver_switch_open(true);
        }
    }

    fn preview_accepted(&self) -> bool {
        self.state.borrow().preferences.nvidia_preview()
            && preview::trouble().is_none()
            && (self.desk.borrow().snapshot.consent.stability
                || diagnostics::snapshot().is_ok_and(|snapshot| snapshot.consent.stability))
    }

    fn play(&self) {
        match self.preview_stage() {
            None => self.start(Activity::Playing),
            Some(Stage::Nightly) => {
                let saved = self.state.borrow_mut().preferences.set_update_channel(Channel::Unstable);
                self.preference_saved(saved);
                self.app().set_page(Page::Updates);
            }
            Some(Stage::Card | Stage::Kernel) => {}
            Some(Stage::Keep) => self.ask_driver(nouveau::keep),
            Some(stage) if self.preview_accepted() => self.preview(stage),
            Some(_) => self.app().set_preview_open(true),
        }
    }

    fn preview(&self, stage: Stage) {
        match stage {
            Stage::Setup | Stage::Update => {
                self.state.borrow_mut().previewing = true;
                self.start(Activity::SettingUp(Step::Nouveau));
            }
            Stage::Switch => {
                self.app().set_driver_switch_back(false);
                self.app().set_driver_switch_open(true);
            }
            _ => self.start(Activity::Playing),
        }
    }

    fn accept_preview(&self) {
        preview::settled();
        self.app().set_preview_trouble(s(""));
        let saved = self.state.borrow_mut().preferences.accept_nvidia_preview();
        self.preference_saved(saved);
        self.changed_diagnostics(en("Couldn’t save the choice: {error}"), || {
            let snapshot = diagnostics::snapshot().map_err(|error| error.to_string())?;
            diagnostics::save(diagnostics::Consent { stability: true, ..snapshot.consent }, snapshot.epoch)
        });
        if let Some(stage) = self.preview_stage() {
            self.preview(stage);
        }
    }

    fn switch_driver(&self, preview: bool) {
        let module = preview.then(|| {
            let state = self.state.borrow();
            let loaded = state.snapshot.as_ref()?.loaded.as_ref().ok()?;
            Some(Module::of(&loaded.resolved.settings))
        });
        match module {
            Some(None) => {}
            Some(module) => self.ask_driver(move || nouveau::ask(module.as_ref(), building)),
            None => self.ask_driver(|| nouveau::ask(None, || {})),
        }
    }

    fn ask_driver(&self, ask: impl FnOnce() -> Asked + Send + 'static) {
        if self.app().get_driver_asking() {
            return;
        }
        self.app().set_driver_asking(true);
        std::thread::spawn(move || {
            let asked = ask();
            post(move |app| {
                app.app().set_driver_asking(false);
                if let Asked::Failed(why) = asked {
                    let log = format!("{}\n{why}\n{}", nouveau::machine(), nouveau::build_log(&why));
                    app.desk.borrow_mut().failed(Report::switch(clock::now() as u64, &log));
                    app.app().set_message(s(said(en("Could not switch the driver: {why}"), &[("why", &said(&why, &[]))])));
                }
                app.refresh();
            });
        });
    }

    pub(super) fn wire_preview(self: &Rc<Self>) {
        let app = self.app();
        let me = self.clone();
        app.on_play(move || me.play());
        let me = self.clone();
        app.on_accept_preview(move || me.accept_preview());
        let me = self.clone();
        app.on_switch_driver(move |preview| me.switch_driver(preview));
    }
}
