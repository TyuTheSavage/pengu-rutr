//! Host snapshots become navigation edges; this module never initializes title input.
use crate::{AppWindow, ControllerFamily, Ink, Nav};
use pengvin_linux::input::{self, ControllerState, Controllers};
use slint::ComponentHandle;
use slint::winit_030::winit::event::WindowEvent;
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Up,
    Down,
    Left,
    Right,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Move(Direction),
    Activate,
    Cancel,
    PreviousTab,
    NextTab,
}

#[derive(Default)]
struct Pad {
    armed: bool,
    buttons: u32,
    stick: Option<Direction>,
}
#[derive(Default)]
pub struct NavigationInput {
    pads: BTreeMap<u64, Pad>,
    owner: Option<u64>,
    last_active: Option<u64>,
    held: Option<Direction>,
    repeat: Duration,
}
fn axis(x: f32, y: f32, previous: Option<Direction>) -> Option<Direction> {
    let magnitude = x.abs().max(y.abs());
    if !magnitude.is_finite() || magnitude < 0.35 {
        return None;
    }
    if previous.is_none() && magnitude < 0.55 {
        return None;
    }
    if x.abs() == y.abs()
        && previous.is_some_and(|direction| match direction {
            Direction::Left => x < 0.0,
            Direction::Right => x > 0.0,
            Direction::Up => y > 0.0,
            Direction::Down => y < 0.0,
        })
    {
        return previous;
    }
    Some(if x.abs() > y.abs() {
        if x > 0.0 {
            Direction::Right
        } else {
            Direction::Left
        }
    } else if y > 0.0 {
        Direction::Up
    } else {
        Direction::Down
    })
}
impl NavigationInput {
    pub fn reset(&mut self) {
        *self = Self {
            last_active: self.last_active,
            ..Self::default()
        };
    }
    // Retain the last navigation controller while neutral. Before anyone has acted,
    // use the first readable device; disconnects and failed reads cannot leave stale hints.
    fn hint_device(&self, connected: &[(u64, ControllerState)]) -> Option<u64> {
        self.last_active
            .filter(|id| connected.iter().any(|(connected, _)| connected == id))
            .or_else(|| connected.first().map(|(id, _)| *id))
    }

    /// `now` is monotonic time supplied by the worker (or a deterministic test clock).
    pub fn poll(&mut self, now: Duration, connected: &[(u64, ControllerState)]) -> Vec<Action> {
        self.pads
            .retain(|id, _| connected.iter().any(|(i, _)| i == id));
        if self.owner.is_some_and(|id| !self.pads.contains_key(&id)) {
            self.owner = None;
            self.held = None;
        }
        let mut actions = Vec::new();
        for &(id, state) in connected {
            let pad = self.pads.entry(id).or_default();
            pad.stick = axis(state.left_x, state.left_y, pad.stick);
            let buttons = state.buttons
                & (input::A
                    | input::B
                    | input::LEFT_SHOULDER
                    | input::RIGHT_SHOULDER
                    | input::UP
                    | input::DOWN
                    | input::LEFT
                    | input::RIGHT);
            let neutral = buttons == 0
                && pad.stick.is_none()
                && state.left_x.abs() < 0.35
                && state.left_y.abs() < 0.35;
            let edges = buttons & !pad.buttons;
            pad.buttons = buttons;
            if !pad.armed {
                pad.armed = neutral;
                continue;
            }
            if neutral {
                if self.owner == Some(id) {
                    self.owner = None;
                    self.held = None;
                }
                continue;
            }
            if self.owner.is_none() {
                if buttons == 0 && pad.stick.is_none() {
                    continue;
                }
                self.owner = Some(id);
            }
            if self.owner != Some(id) {
                continue;
            }
            self.last_active = Some(id);
            let dpad = buttons & (input::UP | input::DOWN | input::LEFT | input::RIGHT);
            let direction = if dpad != 0 {
                let x = i32::from(dpad & input::RIGHT != 0) - i32::from(dpad & input::LEFT != 0);
                let y = i32::from(dpad & input::UP != 0) - i32::from(dpad & input::DOWN != 0);
                axis(x as f32, y as f32, self.held)
            } else {
                pad.stick
            };
            // Buttons act only on edges. Opposing shoulders cancel, including staggered presses.
            if edges & input::B != 0 {
                actions.push(Action::Cancel);
            } else if edges & input::A != 0 {
                actions.push(Action::Activate);
            } else if buttons & (input::LEFT_SHOULDER | input::RIGHT_SHOULDER)
                == input::LEFT_SHOULDER
                && edges & input::LEFT_SHOULDER != 0
            {
                actions.push(Action::PreviousTab);
            } else if buttons & (input::LEFT_SHOULDER | input::RIGHT_SHOULDER)
                == input::RIGHT_SHOULDER
                && edges & input::RIGHT_SHOULDER != 0
            {
                actions.push(Action::NextTab);
            } else if let Some(direction) = direction {
                if self.held != Some(direction) {
                    actions.push(Action::Move(direction));
                    self.repeat = now + Duration::from_millis(350);
                } else if now >= self.repeat {
                    actions.push(Action::Move(direction));
                    self.repeat = now + Duration::from_millis(100);
                }
            }
            self.held = direction;
        }
        actions
    }
}

#[derive(Default)]
struct Flags {
    focused: bool,
    title_running: bool,
    dialogs: u32,
    stopped: bool,
    generation: u64,
}
impl Flags {
    fn token(&self) -> Option<u64> {
        (self.focused && !self.title_running && self.dialogs == 0 && !self.stopped)
            .then_some(self.generation)
    }
}

#[derive(Default)]
pub struct FocusSession {
    flags: Mutex<Flags>,
    changed: Condvar,
}
impl FocusSession {
    fn update(&self, change: impl FnOnce(&mut Flags)) {
        let mut flags = self.flags.lock().unwrap();
        change(&mut flags);
        flags.generation += 1;
        self.changed.notify_all();
    }
    pub fn focused(&self, focused: bool) {
        self.update(|flags| flags.focused = focused);
    }
    fn suspend(&self) {
        self.update(|flags| flags.dialogs += 1);
    }
    fn resume(&self) {
        self.update(|flags| flags.dialogs -= 1);
    }
    fn stop(&self) {
        self.update(|flags| flags.stopped = true);
    }
    fn token(&self) -> Option<u64> {
        self.flags.lock().unwrap().token()
    }
    fn accepts(&self, token: u64) -> bool {
        self.token() == Some(token)
    }
    fn wait(&self) -> Option<u64> {
        let mut flags = self.flags.lock().unwrap();
        loop {
            if flags.stopped {
                return None;
            }
            if let Some(token) = flags.token() {
                return Some(token);
            }
            flags = self.changed.wait(flags).unwrap();
        }
    }
    fn pause(&self, token: u64, interval: Duration) {
        let flags = self.flags.lock().unwrap();
        drop(
            self.changed
                .wait_timeout_while(flags, interval, |flags| flags.token() == Some(token))
                .unwrap(),
        );
    }
}
thread_local! { static SESSION: std::cell::RefCell<Option<Arc<FocusSession>>> = const { std::cell::RefCell::new(None) }; }
// The title can start before the asynchronous controller worker has acquired its window.
fn session() -> Arc<FocusSession> {
    SESSION.with(|s| s.borrow_mut().get_or_insert_default().clone())
}

pub fn title_running(running: bool) {
    session().update(|flags| flags.title_running = running);
}

/// Hiding a window need not produce a focus-loss event.
pub fn window_hidden() {
    session().focused(false);
}

pub(crate) struct NativeDialog(Option<Arc<FocusSession>>);
impl NativeDialog {
    pub(crate) fn suspend() -> Self {
        let session = SESSION.with(|s| s.borrow().clone());
        if let Some(session) = &session {
            session.suspend();
        }
        Self(session)
    }
}
impl Drop for NativeDialog {
    fn drop(&mut self) {
        if let Some(s) = &self.0 {
            s.resume();
        }
    }
}

pub fn window_event(ui: &AppWindow, event: &WindowEvent) {
    match event {
        WindowEvent::Focused(value) => session().focused(*value && ui.window().is_visible()),
        WindowEvent::CursorMoved { .. }
        | WindowEvent::MouseInput { .. }
        | WindowEvent::MouseWheel { .. } => {
            ui.global::<Ink>().set_focus_visible(false);
            ui.global::<Ink>().set_controller_active(false);
        }
        _ => {}
    }
}

pub struct ControllerWorker {
    session: Arc<FocusSession>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl ControllerWorker {
    pub async fn start(ui: &AppWindow) -> std::io::Result<Self> {
        use slint::winit_030::WinitWindowAccessor;
        ui.window()
            .winit_window()
            .await
            .map_err(std::io::Error::other)?;
        let session = session();
        ui.window().with_winit_window(|window| {
            session.focused(ui.window().is_visible() && window.has_focus())
        });
        let weak = ui.as_weak();
        let worker_session = session.clone();
        let worker = std::thread::Builder::new()
            .name("launcher-controller".into())
            .spawn(move || {
                let session = worker_session;
                let mut pads = None;
                let mut input = NavigationInput::default();
                let start = Instant::now();
                let mut previous = None;
                let mut shown_family = None;
                loop {
                    let Some(token) = session.token().or_else(|| {
                        pads = None;
                        session.wait()
                    }) else {
                        return;
                    };
                    if previous != Some(token) {
                        input.reset();
                        shown_family = None;
                        previous = Some(token);
                    }
                    let pads = pads.get_or_insert_with(Controllers::default);
                    let connected: Vec<_> = pads
                        .connected(false)
                        .into_iter()
                        .filter(|(id, _)| pads.is_readable(*id))
                        .map(|(id, state)| (id, pads.by_label(id, state)))
                        .collect();
                    let actions = input.poll(start.elapsed(), &connected);
                    let family = match input.hint_device(&connected) {
                        None => ControllerFamily::Disconnected,
                        Some(id) if pads.is_sony(id) => ControllerFamily::PlayStation,
                        Some(id) if pads.is_nintendo(id) => ControllerFamily::Nintendo,
                        Some(id) if pads.is_steam(id) => ControllerFamily::Steam,
                        _ => ControllerFamily::Xbox,
                    };
                    if shown_family != Some(family) || !actions.is_empty() {
                        let focus = session.clone();
                        if weak
                            .upgrade_in_event_loop(move |ui| {
                                if focus.accepts(token) {
                                    ui.global::<Nav>().set_controller_family(family);
                                    for action in actions {
                                        crate::navigation::dispatch(&ui, action);
                                    }
                                }
                            })
                            .is_err()
                        {
                            return;
                        }
                        shown_family = Some(family);
                    }
                    session.pause(token, Duration::from_millis(8));
                }
            })?;
        Ok(Self {
            session,
            worker: Some(worker),
        })
    }
}
impl Drop for ControllerWorker {
    fn drop(&mut self) {
        SESSION.with(|s| s.borrow_mut().take());
        self.session.stop();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
