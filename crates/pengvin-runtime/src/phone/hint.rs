//! What the player can press, small at the foot of both homes: on the left what opens the window that
//! changes the home, with a gear, and on the right what turns the phone, with an arrow the way it goes.

use std::sync::LazyLock;

use super::Icon;
use super::draw::{square, text};
use super::shape::Pen;
use crate::hud::Hotkey;
use rico::keyboard_events::PadKind;

/// What turns the phone on what the player uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Turns {
    Key(Hotkey),
    /// A press of the right stick of this kind of pad.
    Stick(PadKind),
}

impl Turns {
    /// With the `pad` in use, or the keyboard, where the player may have set no `key`.
    pub(super) fn of(pad: Option<PadKind>, key: Hotkey) -> Option<Self> {
        match pad {
            Some(pad) => Some(Self::Stick(pad)),
            None => key.bound().then_some(Self::Key(key)),
        }
    }
}

/// Both hints, as what the player uses has its buttons.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Hints {
    /// The name of what opens the window.
    pub window: &'static str,
    pub turns: Option<Turns>,
}

/// Faint: it is there for whoever looks for it.
const INK: f32 = 0.62;
const SHADE: f32 = 0.5;
/// How large the arrow and the gear are, and how far from the name.
const SIGN: f32 = 26.0;
const APART: f32 = 6.0;

/// The arrow to the phone's side, and back.
pub(super) static LEFT: LazyLock<Icon> = LazyLock::new(|| arrow(-1.0));
pub(super) static RIGHT: LazyLock<Icon> = LazyLock::new(|| arrow(1.0));

static GEAR: LazyLock<Icon> = LazyLock::new(gear);

/// Draws them from `left` to `right`, around the line `middle`.
pub(super) fn draw(o: &Pen, hints: Hints, arrow: &Icon, [left, right, middle]: [f32; 3]) {
    let (scale, ink) = (o.text_scale(0.0205), [1.0, 1.0, 1.0, INK]);
    let size = (SIGN, SIGN * o.shape.square);
    text(o, left, middle, hints.window, scale, ink, 0);
    let gear = left + o.measure(hints.window, scale).0 + APART + SIGN / 2.0;
    o.image(&GEAR, (gear, middle), size);
    let Some(turns) = hints.turns else { return };
    let name = match turns {
        Turns::Key(key) => key.to_string(),
        Turns::Stick(PadKind::PlayStation | PadKind::Steam) => "R3".to_owned(),
        Turns::Stick(_) => "RS".to_owned(),
    };
    o.image(arrow, (right - SIGN / 2.0, middle), size);
    text(o, right - SIGN - APART, middle, &name, scale, ink, 2);
}

/// The arrow, `way` 1 to the right and -1 to the left: round from that side to the
/// top, where its head is.
fn arrow(way: f32) -> Icon {
    /// In 32 parts from the middle to each side.
    const ROUND: f32 = 18.0;
    const THICK: f32 = 3.4;
    faint(|x, y| {
        let x = x * way;
        let (sin, cos) = 70f32.to_radians().sin_cos();
        // Open between the head and the tail.
        let open = x.min(-x * cos - y * sin);
        let ring = ((x.hypot(y) - ROUND).abs() - THICK).max(open);
        let (along, aside) = (x + 4.0, (y + ROUND).abs());
        let head = (-along).max((along * 12.0 + (aside - 12.0) * 17.0) / 12f32.hypot(17.0));
        edge(ring).max(edge(head))
    })
}

fn gear() -> Icon {
    faint(|x, y| {
        let (far, turn) = (x.hypot(y), y.atan2(x));
        let teeth = ((turn * 8.0).cos() * 3.0).clamp(-1.0, 1.0) * 2.8;
        edge(far - 18.5 - teeth).min(edge(8.0 - far))
    })
}

/// How much of a point is within a shape whose edge is `far` from it, less than 0 inside.
fn edge(far: f32) -> f32 {
    (0.5 - far).clamp(0.0, 1.0)
}

/// What `there` has at each point, with its shade.
fn faint(there: impl Fn(f32, f32) -> f32) -> Icon {
    square(64, |x, y| {
        let (ink, shade) = (INK * there(x, y), SHADE * there(x - 3.4, y - 6.8));
        let all = ink + shade * (1.0 - ink);
        let light = if all > 0.0 { 255.0 * ink / all } else { 0.0 };
        [light, light, light, all * 255.0]
    })
}
