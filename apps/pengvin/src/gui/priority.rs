use std::rc::Rc;

use super::view::s;
use super::{App, post, said};
use pengvin_gui::locale::en;
use crate::priority::{self, Asked, State, Status};

impl App {
    pub(super) fn read_priority(&self) {
        std::thread::spawn(|| {
            priority::update();
            let status = priority::status();
            post(move |app| app.show_priority(status));
        });
    }

    pub(super) fn show_priority(&self, status: Status) {
        let app = self.app();
        app.set_priority_offered(status.state != State::Missing);
        app.set_priority_on(matches!(status.state, State::On | State::Old));
        app.set_priority_old(status.state == State::Old);
        app.set_priority_other(s(status.other.as_deref().unwrap_or_default()));
        let asked_before = self.state.borrow().preferences.priority_dismissed();
        app.set_priority_invite(status.state == State::Off && status.other.is_none() && !asked_before);
    }

    fn change_priority(&self, on: bool) {
        if self.app().get_priority_asking() {
            return;
        }
        self.app().set_priority_asking(true);
        std::thread::spawn(move || {
            let asked = priority::ask(on);
            priority::update();
            let status = priority::status();
            post(move |app| {
                app.app().set_priority_asking(false);
                match asked {
                    Asked::Done => {
                        let saved = app.state.borrow_mut().preferences.dismiss_priority();
                        app.preference_saved(saved);
                        app.success(if on { en("CPU priority is on.") } else { en("CPU priority is off and removed.") }.to_owned());
                    }
                    Asked::Dismissed => {}
                    Asked::Failed(why) => app.app().set_message(s(said(
                        if on { en("Could not turn on CPU priority: {why}") } else { en("Could not turn off CPU priority: {why}") },
                        &[("why", &why.to_string())],
                    ))),
                }
                app.show_priority(status);
            });
        });
    }

    pub(super) fn wire_priority(self: &Rc<Self>) {
        let app = self.app();
        let me = self.clone();
        app.on_change_priority(move |on| me.change_priority(on));
        let me = self.clone();
        app.on_dismiss_priority(move || {
            me.app().set_priority_invite(false);
            let saved = me.state.borrow_mut().preferences.dismiss_priority();
            me.preference_saved(saved);
        });
    }
}
