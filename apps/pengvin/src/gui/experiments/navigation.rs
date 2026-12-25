use std::rc::Rc;

use pengvin_experiments::{session::Command, studio::Action};
use pengvin_gui::locale::en;
use pengvin_gui::{
    Destination, ExperimentDetail, ExperimentNav,
    slint::{ComponentHandle, Model, ModelRc, VecModel},
};
use serde_json::Value;

use super::{App, result, s};

const ADMIN: i32 = 2;

impl App {
    pub(super) fn experiment_nav(&self) -> ExperimentNav<'_> {
        self.ui.global::<ExperimentNav>()
    }

    pub(in crate::gui) fn dismiss_experiment_detail(&self) {
        let nav = self.experiment_nav();
        nav.set_detail(ExperimentDetail::None);
        nav.set_pending(Default::default());
        nav.set_detail_error(Default::default());
        nav.set_result(Default::default());
        nav.set_source(Default::default());
        nav.set_source_title(Default::default());
    }

    pub(super) fn wire_experiment_navigation(self: &Rc<Self>) {
        let nav = self.experiment_nav();
        let trail = Rc::new(VecModel::<Destination>::default());
        nav.set_trail(ModelRc::from(trail.clone()));
        let me = self.clone();
        nav.on_switch_tab(move |tab| {
            me.dismiss_experiment_detail();
            me.experiment_nav().set_tab(tab);
            if tab == ADMIN {
                me.request_studio(Action::Refresh);
            }
        });
        let me = self.clone();
        let path = trail.clone();
        nav.on_back(move || {
            let nav = me.experiment_nav();
            if nav.get_detail() != ExperimentDetail::None || !nav.get_pending().is_empty() {
                me.dismiss_experiment_detail();
            } else if nav.get_tab() == ADMIN
                && let Some(i) = path.row_count().checked_sub(1)
            {
                path.remove(i);
            }
        });
        let me = self.clone();
        let path = trail.clone();
        nav.on_reset(move || {
            me.dismiss_experiment_detail();
            path.clear();
        });
        let me = self.clone();
        nav.on_visit(move |anchor, target| {
            me.dismiss_experiment_detail();
            let same = |d: &Destination| d.key == target.key && d.machine == target.machine;
            if same(&anchor) {
                trail.clear();
            } else if let Some(previous) = trail.iter().position(|entry| same(&entry)) {
                while trail.row_count() > previous + 1 {
                    trail.remove(trail.row_count() - 1);
                }
            } else {
                trail.push(target);
            }
        });
        let me = self.clone();
        nav.on_preview(move |offer| {
            let Ok(id) = offer.key.parse() else { return };
            let session = me.experiments.borrow();
            let Some(session) = session.as_ref() else {
                return;
            };
            let nav = me.experiment_nav();
            nav.set_source_title(offer.title);
            nav.set_pending(offer.key);
            nav.set_detail(ExperimentDetail::Source);
            session.send(Command::Preview { id });
        });
        let me = self.clone();
        nav.on_open_result(move |row| {
            let nav = me.experiment_nav();
            if !row.record.is_empty()
                && let Some(session) = me.experiments.borrow().as_ref()
            {
                nav.set_pending(row.record.clone());
                session.send(Command::Detail(row.record.to_string()));
            }
            nav.set_result(row);
            nav.set_detail(ExperimentDetail::Result);
        });
        let me = self.clone();
        nav.on_open_run(move |id| {
            if me.request_studio(Action::Detail(id.to_string())) {
                me.experiment_nav().set_pending(id);
            }
        });
    }

    pub(super) fn receive_source(&self, id: i64, patches: anyhow::Result<Vec<String>>) {
        let nav = self.experiment_nav();
        if nav.get_detail() != ExperimentDetail::Source || nav.get_pending() != id.to_string() {
            return;
        }
        nav.set_pending(Default::default());
        let source = match patches {
            Ok(patches) => patches.join("\n"),
            Err(error) => error.to_string(),
        };
        nav.set_source(s(if source.is_empty() {
            en("No source changes.")
        } else {
            &source
        }));
    }

    pub(super) fn receive_history(&self, id: String, row: anyhow::Result<Value>) {
        let nav = self.experiment_nav();
        if nav.get_tab() == ADMIN
            || nav.get_detail() != ExperimentDetail::Result
            || nav.get_pending() != id
        {
            return;
        }
        nav.set_pending(Default::default());
        match row {
            Ok(data) => nav.set_result(result(&data)),
            Err(error) => {
                tracing::warn!(?error, "could not load experiment detail");
                nav.set_detail_error(s(en("Couldn't read the full result on this PC.")));
            }
        }
    }

    pub(super) fn receive_studio_run(&self, id: String, data: Value) {
        let nav = self.experiment_nav();
        if nav.get_tab() == ADMIN && nav.get_pending() == id {
            nav.set_pending(Default::default());
            nav.set_result(result(&data));
            nav.set_detail(ExperimentDetail::Result);
        }
    }

    pub(super) fn cancel_studio_read(&self) {
        let nav = self.experiment_nav();
        if nav.get_tab() == ADMIN {
            nav.set_pending(Default::default());
        }
    }
    pub(in crate::gui) fn experiment_back(
        &self,
        event: &crate::gui::winit::event::WindowEvent,
    ) -> bool {
        use crate::gui::winit::{
            event::{ElementState, MouseButton, WindowEvent},
            keyboard::{Key, NamedKey},
        };
        let back = match event {
            WindowEvent::KeyboardInput { event, .. } => {
                event.state == ElementState::Pressed
                    && !event.repeat
                    && matches!(
                        event.logical_key,
                        Key::Named(NamedKey::Escape | NamedKey::BrowserBack)
                    )
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Back,
                ..
            } => true,
            _ => false,
        };
        if back && !pengvin_gui::navigation::dismiss_popup(&self.ui) {
            self.experiment_nav().invoke_back();
        }
        back
    }
}
