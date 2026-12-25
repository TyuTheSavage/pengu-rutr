use crate::controller::{Action, Direction};
use crate::{App, AppWindow, Ink, Nav, Page};
use i_slint_core::input::FocusReason;
use i_slint_core::item_tree::{ItemRc, ParentItemTraversalMode};
use i_slint_core::items::{AccessibleRole, Flickable, FocusScope, ScrollBehavior, TextInput};
use i_slint_core::lengths::LogicalLength;
use i_slint_core::window::{WindowInner, WindowKind};
use slint::platform::{Key, WindowEvent};
use slint::{ComponentHandle, SharedString};
use std::cell::Cell;
use std::ops::ControlFlow;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

impl Rect {
    fn of(item: &ItemRc) -> Self {
        let geometry = item.geometry();
        let origin = item.map_to_window(geometry.origin);
        Self {
            x: origin.x,
            y: origin.y,
            width: geometry.size.width,
            height: geometry.size.height,
        }
    }

    /// The part of it `view` shows, when it is longer than the view.
    fn seen_in(self, view: Rect) -> Self {
        if self.height <= view.height {
            return self;
        }
        let y = self.y.clamp(view.y, view.y + view.height);
        let end = (self.y + self.height).clamp(view.y, view.y + view.height);
        Self {
            y,
            height: end - y,
            ..self
        }
    }

    fn overlaps(&self, other: &Rect) -> bool {
        self.x < other.x + other.width
            && other.x < self.x + self.width
            && self.y < other.y + other.height
            && other.y < self.y + self.height
    }

    fn distance(&self, other: &Rect) -> f32 {
        let x = (self.x + self.width / 2.0) - (other.x + other.width / 2.0);
        let y = (self.y + self.height / 2.0) - (other.y + other.height / 2.0);
        x * x + y * y
    }
}

struct Control {
    item: ItemRc,
    rect: Rect,
    scrollers: Vec<ItemRc>,
    scrolled_out_of: Option<ItemRc>,
}

impl Control {
    fn of(item: &ItemRc) -> Option<Self> {
        if !takes_focus(item) {
            return None;
        }
        let rect = Rect::of(item);
        if rect.width <= 0.0 || rect.height <= 0.0 {
            return None;
        }
        let mut scrollers = Vec::new();
        let mut hider = None;
        let mut parent = item.parent_item(ParentItemTraversalMode::StopAtPopups);
        while let Some(ancestor) = parent {
            let scroller = ancestor.downcast::<Flickable>().is_some();
            if hider.is_none()
                && ancestor.borrow().as_ref().clips_children()
                && !Rect::of(&ancestor).overlaps(&rect)
            {
                hider = Some((ancestor.clone(), scroller));
            }
            if scroller {
                scrollers.push(ancestor.clone());
            }
            parent = ancestor.parent_item(ParentItemTraversalMode::StopAtPopups);
        }
        let scrolled_out_of = match hider {
            None if item.is_visible() => None,
            Some((scroller, true)) if scroller.is_visible() => Some(scroller),
            _ => return None,
        };
        Some(Self {
            item: item.clone(),
            rect: scrollers
                .iter()
                .fold(rect, |rect, view| rect.seen_in(Rect::of(view))),
            scrollers,
            scrolled_out_of,
        })
    }

    /// The view it is longer than, when there is more of it in `direction`.
    fn continues(&self, direction: Direction) -> Option<(&ItemRc, f32)> {
        let whole = Rect::of(&self.item);
        self.scrollers.iter().find_map(|scroller| {
            let view = Rect::of(scroller);
            let more = match direction {
                Direction::Up => view.y - whole.y,
                Direction::Down => whole.y + whole.height - (view.y + view.height),
                _ => 0.0,
            };
            (whole.height > view.height && more > 0.5).then_some((scroller, view.height))
        })
    }

    fn reachable_from(&self, current: &Control) -> bool {
        self.scrolled_out_of
            .as_ref()
            .is_none_or(|scroller| current.scrollers.contains(scroller))
    }
}

fn takes_focus(item: &ItemRc) -> bool {
    if let Some(scope) = item.downcast::<FocusScope>() {
        let scope = scope.as_pin_ref();
        // Main tabs use the shoulders; retain their normal keyboard and mouse focus.
        return scope.enabled()
            && scope.focus_on_tab_navigation()
            && item.accessible_role() != AccessibleRole::Tab;
    }
    item.downcast::<TextInput>().is_some_and(|input| {
        let input = input.as_pin_ref();
        input.enabled() && !input.read_only()
    })
}

struct Scope {
    controls: Vec<Control>,
    popup: bool,
}

impl Scope {
    fn of(window: &WindowInner) -> Self {
        let popup = window
            .active_popups()
            .iter()
            .rev()
            .find(|popup| !matches!(popup.window_kind, WindowKind::ToolTip))
            .map(|popup| popup.component.clone());
        let root = ItemRc::new_root(popup.clone().unwrap_or_else(|| window.component()));
        let mut controls = Vec::new();
        root.visit_descendants(|item| {
            controls.extend(Control::of(item));
            ControlFlow::<()>::Continue(())
        });
        Self {
            controls,
            popup: popup.is_some(),
        }
    }

    fn focused(&self, window: &WindowInner) -> Option<&Control> {
        let item = window.focus_item.borrow().upgrade()?;
        self.controls.iter().find(|control| control.item == item)
    }

    fn holds_focus(&self, window: &WindowInner) -> bool {
        let mut focused = window.focus_item.borrow().upgrade();
        while let Some(item) = focused {
            if self.controls.iter().any(|control| control.item == item) {
                return true;
            }
            focused = item.parent_item(ParentItemTraversalMode::StopAtPopups);
        }
        false
    }

    fn first(&self, top: f32, left: f32) -> Option<&Control> {
        let shown = |control: &&Control| control.scrolled_out_of.is_none();
        let order = |a: &&Control, b: &&Control| {
            a.rect
                .y
                .total_cmp(&b.rect.y)
                .then(a.rect.x.total_cmp(&b.rect.x))
        };
        self.controls
            .iter()
            .filter(shown)
            .filter(|control| control.rect.y >= top && control.rect.x >= left)
            .min_by(order)
            .or_else(|| self.controls.iter().filter(shown).min_by(order))
    }

    fn nearest(&self, rect: &Rect) -> Option<&Control> {
        self.controls
            .iter()
            .filter(|control| control.scrolled_out_of.is_none())
            .min_by(|a, b| a.rect.distance(rect).total_cmp(&b.rect.distance(rect)))
    }

    fn neighbor(&self, current: &Control, direction: Direction) -> Option<&Control> {
        let reachable: Vec<_> = self
            .controls
            .iter()
            .filter(|control| control.item != current.item && control.reachable_from(current))
            .collect();
        let rects: Vec<_> = reachable.iter().map(|control| control.rect).collect();
        neighbor(&current.rect, &rects, direction).map(|index| reachable[index])
    }
}

fn neighbor(current: &Rect, candidates: &[Rect], direction: Direction) -> Option<usize> {
    let vertical = matches!(direction, Direction::Up | Direction::Down);
    let forward = matches!(direction, Direction::Down | Direction::Right);
    let axes = |r: &Rect| {
        if vertical {
            (r.y, r.height, r.x, r.width)
        } else {
            (r.x, r.width, r.y, r.height)
        }
    };
    let (start, size, cross, span) = axes(current);
    let rank = |r: &Rect| {
        let (s, z, c, n) = axes(r);
        let apart = !(c < cross + span && cross < c + n);
        let edge = if forward {
            s - (start + size)
        } else {
            start - (s + z)
        }
        .max(0.0);
        let offset = ((c + n / 2.0) - (cross + span / 2.0)).abs();
        (apart, edge, offset)
    };
    let ahead: Vec<_> = candidates
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            let (s, z, _, _) = axes(r);
            if forward {
                s + z / 2.0 > start + size / 2.0
            } else {
                s + z / 2.0 < start + size / 2.0
            }
        })
        .map(|(index, r)| (index, r, rank(r)))
        .collect();
    let (_, nearest, (apart, _, _)) = *ahead
        .iter()
        .min_by(|(_, _, a), (_, _, b)| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)))?;
    let (from, length, _, _) = axes(nearest);
    ahead
        .iter()
        .filter(|(_, r, rank)| {
            let (s, z, _, _) = axes(r);
            rank.0 == apart && s < from + length && from < s + z
        })
        .min_by(|(_, _, a), (_, _, b)| a.2.total_cmp(&b.2).then(a.1.total_cmp(&b.1)))
        .map(|(index, _, _)| *index)
}

fn scroll(scroller: &ItemRc, direction: Direction, distance: f32) -> bool {
    let Some(flickable) = scroller.downcast::<Flickable>() else {
        return false;
    };
    let flickable = flickable.as_pin_ref();
    let lowest = (scroller.geometry().size.height - flickable.content_height().get()).min(0.0);
    let from = flickable.content_y().get();
    let to = match direction {
        Direction::Down => (from - distance).max(lowest),
        Direction::Up => (from + distance).min(0.0),
        _ => from,
    };
    if (to - from).abs() < 0.5 {
        return false;
    }
    flickable.content_y.set(LogicalLength::new(to));
    true
}

thread_local! { static LAST: Cell<Option<(Page, Rect)>> = const { Cell::new(None) }; }

fn focus(ui: &AppWindow, control: &Control) {
    WindowInner::from_pub(ui.window()).set_focus_item(
        &control.item,
        true,
        FocusReason::TabNavigation,
    );
    if !ui.global::<Ink>().get_motion() {
        control
            .item
            .try_scroll_into_visible(ScrollBehavior::Instant);
    }
    LAST.set(Some((ui.global::<App>().get_page(), control.rect)));
}

fn establish(ui: &AppWindow, scope: &Scope) {
    let page = ui.global::<App>().get_page();
    let remembered = LAST
        .get()
        .filter(|(last, _)| !scope.popup && *last == page)
        .and_then(|(_, rect)| scope.nearest(&rect));
    let top = if scope.popup {
        f32::NEG_INFINITY
    } else {
        ui.global::<Ink>().get_header_height()
    };
    let shell = matches!(
        page,
        Page::Settings | Page::Profiles | Page::Logs | Page::Captures | Page::Updates | Page::Privacy
    );
    let left = if shell && !scope.popup { ui.global::<Nav>().get_sidebar_width() } else { 0.0 };
    if let Some(control) = remembered.or_else(|| scope.first(top, left)) {
        focus(ui, control);
    }
}

fn step(ui: &AppWindow, scope: &Scope, direction: Direction) {
    let window = WindowInner::from_pub(ui.window());
    let Some(current) = scope.focused(window) else {
        return establish(ui, scope);
    };
    if matches!(direction, Direction::Left | Direction::Right)
        && current.item.accessible_role() == AccessibleRole::Slider
    {
        return press(ui, arrow(direction));
    }
    // A README is read to its end before the focus leaves it.
    if let Some((view, height)) = current.continues(direction)
        && scroll(view, direction, height / 2.0)
    {
        return;
    }
    let target = scope.neighbor(current, direction);
    let stays_in = |scroller: &ItemRc| target.is_some_and(|t| t.scrollers.contains(scroller));
    let scrolled = current.scrollers.iter().find(|scroller| {
        !stays_in(scroller) && scroll(scroller, direction, current.rect.height + 24.0)
    });
    let Some(scroller) = scrolled else {
        match target {
            Some(target) => focus(ui, target),
            None if scope.popup => press(ui, arrow(direction)),
            None => {}
        }
        return;
    };
    let scope = Scope::of(window);
    if let Some(current) = scope.focused(window)
        && let Some(target) = scope.neighbor(current, direction)
        && target.scrollers.contains(scroller)
    {
        focus(ui, target);
    }
}

fn arrow(direction: Direction) -> Key {
    match direction {
        Direction::Up => Key::UpArrow,
        Direction::Down => Key::DownArrow,
        Direction::Left => Key::LeftArrow,
        Direction::Right => Key::RightArrow,
    }
}

fn press(ui: &AppWindow, key: Key) {
    let text: SharedString = key.into();
    ui.window()
        .dispatch_event(WindowEvent::KeyPressed { text: text.clone() });
    ui.window()
        .dispatch_event(WindowEvent::KeyReleased { text });
}

fn settle(ui: &AppWindow) {
    if !ui.global::<Ink>().get_controller_active() {
        return;
    }
    let window = WindowInner::from_pub(ui.window());
    let scope = Scope::of(window);
    if !scope.holds_focus(window) {
        establish(ui, &scope);
    }
}

/// Presses the control with the English `label`, as the window's language shows it.
pub fn activate(ui: &AppWindow, label: &str) -> std::io::Result<()> {
    use i_slint_core::accessibility::AccessibleStringProperty;
    let shown = crate::locale::lookup(&ui.global::<crate::Locale>().get_language(), label);
    let scope = Scope::of(WindowInner::from_pub(ui.window()));
    let control = scope
        .controls
        .iter()
        .find(|control| {
            control
                .item
                .accessible_string_property(AccessibleStringProperty::Label)
                .as_deref()
                == Some(shown.as_str())
        })
        .ok_or_else(|| std::io::Error::other(format!("No control named {label}")))?;
    focus(ui, control);
    press(ui, Key::Return);
    Ok(())
}

pub fn dismiss_popup(ui: &AppWindow) -> bool {
    if !popup_open(ui) {
        return false;
    }
    WindowInner::from_pub(ui.window()).close_top_popup();
    true
}

pub fn window_has_popup(window: &slint::Window) -> bool {
    WindowInner::from_pub(window)
        .active_popups()
        .iter()
        .any(|popup| !matches!(popup.window_kind, WindowKind::ToolTip))
}

pub fn popup_open(ui: &AppWindow) -> bool {
    window_has_popup(ui.window())
}

pub fn dispatch(ui: &AppWindow, action: Action) {
    ui.invoke_skip_intro();
    ui.global::<Ink>().set_focus_visible(true);
    ui.global::<Ink>().set_controller_active(true);
    let window = WindowInner::from_pub(ui.window());
    let scope = Scope::of(window);
    let focused = scope.focused(window);
    if let Some(control) = focused {
        LAST.set(Some((ui.global::<App>().get_page(), control.rect)));
    }
    match action {
        Action::Move(direction) => step(ui, &scope, direction),
        Action::Activate if focused.is_some() => press(ui, Key::Return),
        Action::Activate => establish(ui, &scope),
        // Escape and Nav.cancel would otherwise dismiss the card and the modal underneath in one press.
        Action::Cancel if ui.global::<crate::GraphicsHelp>().get_active() > 0 => {
            ui.global::<crate::GraphicsHelp>().invoke_dismiss();
            return;
        }
        Action::Cancel => {
            press(ui, Key::Escape);
            if !scope.popup {
                let nav = ui.global::<Nav>();
                nav.set_cancel(nav.get_cancel().wrapping_add(1));
            }
        }
        Action::PreviousTab | Action::NextTab if scope.popup => {}
        Action::PreviousTab | Action::NextTab => {
            let app = ui.global::<App>();
            let nav = ui.global::<Nav>();
            let pages = [
                Page::Experiments,
                Page::Settings,
                Page::Home,
                Page::Mods,
                Page::Benchmark,
            ];
            // While a switch fades, the next press counts from where it lands.
            let from = if nav.get_leaving() {
                pages.iter().position(|page| *page == nav.get_target()).map_or(app.get_main_tab(), |at| at as i32)
            } else {
                app.get_main_tab()
            };
            let tab = from + if action == Action::NextTab { 1 } else { -1 };
            if let Some(page) = usize::try_from(tab).ok().and_then(|tab| pages.get(tab)) {
                ui.invoke_switch_tab(*page);
            }
        }
    }
    let weak = ui.as_weak();
    slint::Timer::single_shot(Duration::ZERO, move || {
        if let Some(ui) = weak.upgrade() {
            settle(&ui);
        }
    });
}
