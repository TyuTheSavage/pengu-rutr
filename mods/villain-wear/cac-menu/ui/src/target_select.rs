//! Who the menu edits (owner 12-11), on the Character screen: "Me" (the played lead), "Nearest NPC" (the closest
//! person in the world) or "Create NPC" (a person of the model chosen in Models, made in front of the player, behind a
//! confirm), plus the Jason / Lucia edit swap, Keep NPC, Play as NPC (behind a confirm) and Back to the lead. Plain data
//! and wording only: the App queues `TargetAsk`s for the host and shows what the host reports (`TargetView`); it never
//! acts on the title.

use cac_core::Gender;

/// The selector's three choices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Choice {
    #[default]
    Me,
    Nearest,
    Create,
}

pub const CHOICES: [(Choice, &str); 3] = [(Choice::Me, "Me"), (Choice::Nearest, "Nearest NPC"), (Choice::Create, "Create NPC")];

/// What the App asks of the host (drained with `App::take_target_asks`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetAsk {
    /// Edit the played lead (Me) or the nearest person.
    Select(Choice),
    /// Confirmed: create a person of this model in front of the player and edit them.
    CreateNpc { key: u64 },
    /// Edit the other lead instead (or back).
    SwapLead,
    /// The created person stays in the world after the menu closes.
    KeepNpc,
    /// Confirmed: play as the person being edited.
    PlayAsNpc,
    /// Back to the story character after playing as a person.
    SwitchBack,
    /// Restore Original: take the appearance swap's look off the played lead (findings/DV-appearance-swap.md).
    RestoreLook,
    /// Put the appearance swap's look back on the played lead (after a Restore Original or a pause).
    WearLook,
}

/// What the host reports about the target.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TargetView {
    /// The host can change the target at all (the preview copy is on).
    pub available: bool,
    /// What is edited now; None while nothing stands (getting ready, or refused).
    pub current: Option<Current>,
    /// The played lead (None: an NPC is played, or not known).
    pub played: Option<Gender>,
    /// The person's model key (Nearest / Create).
    pub npc_model: u64,
    pub kept: bool,
    pub playing_npc: bool,
    pub busy: bool,
    /// The played lead's appearance swap (owner 12-11: Lucia wears Vicki's look): (wearing it now, the look's name);
    /// None when the lead has no look set or the feature is off.
    pub look: Option<(bool, String)>,
}

/// The target that stands now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Current {
    /// A lead: the played one (`partner` false) or the other one.
    Lead { male: bool, partner: bool },
    Nearest,
    Created,
    /// A character tried on in the player's place (Random character, a model applied in the menu).
    Standing,
}

impl TargetView {
    pub fn choice(&self) -> Option<Choice> {
        self.current.map(|c| match c {
            Current::Lead { .. } => Choice::Me,
            Current::Nearest => Choice::Nearest,
            Current::Created | Current::Standing => Choice::Create,
        })
    }
}

/// A question the App asks before it queues an ask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Confirm {
    Create { key: u64, name: String },
    PlayAs { name: String },
}

impl Confirm {
    pub fn title(&self) -> String {
        match self {
            Confirm::Create { name, .. } => format!("Create {name}?"),
            Confirm::PlayAs { name } => format!("Play as {name}?"),
        }
    }
    pub fn body(&self) -> String {
        match self {
            Confirm::Create { .. } => "A new person of this model appears in front of you and is dressed instead of your character. They are removed when the menu closes unless you press Keep NPC.".into(),
            // findings/CQ C: the confirm text for playing as a model
            Confirm::PlayAs { .. } => "Missions, phone and wardrobe belong to Jason and Lucia and may not work as this character. Do not save while playing as an NPC, and switch back before a mission or a story scene.".into(),
        }
    }
    pub fn yes(&self) -> &'static str {
        match self {
            Confirm::Create { .. } => "Create",
            Confirm::PlayAs { .. } => "Play",
        }
    }
    /// The ask the second button queues.
    pub fn ask(&self) -> TargetAsk {
        match self {
            Confirm::Create { key, .. } => TargetAsk::CreateNpc { key: *key },
            Confirm::PlayAs { .. } => TargetAsk::PlayAsNpc,
        }
    }
}

fn lead_name(male: bool) -> &'static str {
    if male { "Jason" } else { "Lucia" }
}

/// The swap button's label: the lead not edited now ("Edit Lucia" while Jason is edited). None while a person is played.
pub fn swap_label(edited_male: bool, playing_npc: bool) -> Option<String> {
    (!playing_npc).then(|| format!("Edit {}", lead_name(!edited_male)))
}

/// One line under the selector: what is edited and what happens to it.
pub fn status_line(v: &TargetView, npc_name: &str) -> String {
    if !v.available {
        return "Needs the preview copy (preview_copy = on in villain-wear-render.txt).".into();
    }
    if v.busy || v.current.is_none() {
        return if v.playing_npc { "You are playing as an NPC. Getting ready...".into() } else { "Getting ready...".into() };
    }
    let tail = if v.playing_npc { " You are playing as an NPC: Back returns you to your character." } else { "" };
    let main = match v.current {
        Some(Current::Lead { male, partner: false }) => format!("Editing {} (you). Wear changes {}'s outfit.", lead_name(male), lead_name(male)),
        Some(Current::Lead { male, partner: true }) => {
            let n = lead_name(male);
            format!("Editing {n}. Wear dresses {n} at once, so {n} joins you wearing it.")
        }
        Some(Current::Nearest) => format!("Editing {npc_name}, the nearest person. They stay in the world."),
        Some(Current::Created) if v.kept => format!("Editing {npc_name}. Kept: they stay after the menu closes."),
        Some(Current::Created) => format!("Editing {npc_name}. Removed when the menu closes unless you press Keep NPC."),
        Some(Current::Standing) => format!("Trying on {npc_name}. Wear makes you this character."),
        None => String::new(),
    };
    format!("{main}{tail}")
}

/// The two action buttons under the selector for this state (asked choice, host view).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    SwapLead,
    KeepNpc,
    PlayNpc,
    PlayBack,
    /// Restore Original (the appearance swap's look comes off) or its way back on.
    RestoreLook,
    WearLook,
}

pub fn actions(asked: Choice, v: &TargetView) -> [Option<Action>; 2] {
    if v.playing_npc {
        return [Some(Action::PlayBack), None];
    }
    match asked {
        Choice::Me => [Some(Action::SwapLead), v.look.as_ref().map(|(on, _)| if *on { Action::RestoreLook } else { Action::WearLook })],
        Choice::Nearest => [None, Some(Action::PlayNpc)],
        Choice::Create => [(!v.kept).then_some(Action::KeepNpc), Some(Action::PlayNpc)],
    }
}

pub fn action_label(a: Action, edited_male: bool, played: Option<Gender>) -> String {
    match a {
        Action::SwapLead => swap_label(edited_male, false).unwrap_or_default(),
        Action::KeepNpc => "Keep NPC".into(),
        Action::PlayNpc => "Play as NPC".into(),
        Action::PlayBack => format!("Back to {}", played.map_or("your character", |g| if g == Gender::Male { "Jason" } else { "Lucia" })),
        Action::RestoreLook => "Restore Original".into(),
        Action::WearLook => "Wear the look".into(),
    }
}

/// `action_label` with the host view: the appearance look's name on its button ("Wear Vicki's look").
pub fn action_text(a: Action, edited_male: bool, v: &TargetView) -> String {
    match (a, &v.look) {
        (Action::WearLook, Some((_, name))) if !name.is_empty() => format!("Wear {name}'s look"),
        _ => action_label(a, edited_male, v.played),
    }
}
